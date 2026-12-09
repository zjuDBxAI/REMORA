"""Product lookup prediction and loss-gated discrete recoding."""
import numpy as np
import torch
from .pools import centered
def reconstruct(books, labels, kind):
    parts = [books[g][labels[:, g].long()] for g in range(len(books))]
    return torch.cat(parts, dim=1) if kind == 'product' else torch.stack(parts).sum(0)



def predict(pools, codes, features, books, kind, device='cpu', batch=65536):
    """LUT reference, evaluated outside all online timers."""
    bt = torch.as_tensor(books, device=device)
    unique, inverse = np.unique(pools.query_ids, return_inverse=True)
    lut_chunks = []
    with torch.no_grad():
        for start in range(0, len(unique), 512):
            f = torch.as_tensor(features[unique[start:start+512]], device=device)
            if kind == 'product':
                lut = torch.einsum('qgw,gkw->qgk', f.reshape(len(f), len(books), -1), bt)
            else:
                lut = torch.einsum('qd,gkd->qgk', f, bt)
            lut_chunks.append(lut.cpu().numpy())
    luts = np.concatenate(lut_chunks)
    owners = np.repeat(inverse, np.diff(pools.offsets))
    out = np.zeros(pools.event_count, dtype=np.float32)
    for start in range(0, pools.event_count, batch):
        end = min(start+batch, pools.event_count)
        c = codes[pools.node_ids[start:end]]
        for g in range(len(books)):
            out[start:end] += luts[owners[start:end], g, c[:, g]]
    return out



def objective(pools, prediction, codes, books, kind, nodes, targets, penalty, center=True):
    lengths = np.diff(pools.offsets)
    error = pools.targets.astype(np.float64)-prediction
    means = np.add.reduceat(error, pools.offsets[:-1])/lengths
    ce = error-np.repeat(means, lengths) if center else error
    terminal = float(np.sum(np.add.reduceat(ce*ce, pools.offsets[:-1])/lengths))
    geometry = 0.
    for start in range(0, len(nodes), 4096):
        sl = slice(start, start+4096)
        rec = reconstruct(torch.from_numpy(books), torch.from_numpy(codes[nodes[sl]]), kind).numpy()
        geometry += float(np.dot(penalty[sl], np.sum((rec.astype(np.float64)-targets[sl])**2, axis=1)))
    return dict(total=terminal+geometry, terminal=terminal, geometry=geometry)



def mm_reencode(pools, codes, features, books, kind, nodes, targets, penalty,
                selected_nodes, device, max_elements=2_000_000, center=True):
    """Full-pool centered majorizer; simultaneous node updates, group acceptance.

    Works for overlapping/full-dimensional books: the geometry target subtracts
    the other seven books. Neither arbitrary query-specific codes nor Euclidean
    greedy RVQ is substituted for the shared centered objective.
    """
    pred = predict(pools, codes, features, books, kind, device)
    lengths = np.diff(pools.offsets)
    eq = np.repeat(pools.query_ids, lengths)
    w = np.repeat(1./lengths, lengths)
    order = np.argsort(pools.node_ids, kind='stable')
    unique, starts, counts = np.unique(pools.node_ids[order], return_index=True, return_counts=True)
    if not np.array_equal(unique, nodes):
        raise ValueError('Training target ordering mismatch')
    chosen = np.searchsorted(nodes, selected_nodes)
    if np.any(chosen >= len(nodes)) or not np.array_equal(nodes[chosen], selected_nodes):
        raise ValueError('Selected unseen nodes')
    bt = torch.as_tensor(books, device=device); groups, count, width = books.shape
    ft = torch.as_tensor(features, device=device)
    history = []
    with torch.no_grad():
        for g in range(groups):
            before = objective(pools, pred, codes, books, kind, nodes, targets, penalty, center=center)
            error = pools.targets.astype(np.float64)-pred
            desired = pred+(centered(error, pools.offsets) if center else error)
            original = codes[:, g].copy()
            for bucket in np.unique(np.ceil(np.log2(counts[chosen])).astype(int)):
                records = chosen[np.ceil(np.log2(counts[chosen])).astype(int) == bucket]
                padded = 1 << int(bucket); step = max(1, max_elements//(padded*count))
                for start in range(0, len(records), step):
                    rr = records[start:start+step]; ids = nodes[rr]
                    positions = np.arange(padded)[None, :]
                    mask = (positions < counts[rr, None]).astype(np.float32)
                    # Keep padded entries at event0, exactly as the former loop.
                    positions = starts[rr, None]+np.minimum(positions, counts[rr, None]-1)
                    em = np.where(mask != 0, order[positions], 0)
                    wt = torch.as_tensor(w[em]*mask, dtype=torch.float32, device=device)
                    f = ft[torch.as_tensor(eq[em], device=device)]
                    labels = torch.as_tensor(codes[ids], device=device)
                    old = bt[g, labels[:, g].long()]
                    if kind == 'product':
                        f = f[:, :, g*width:(g+1)*width]
                        y = torch.as_tensor(targets[rr, g*width:(g+1)*width], device=device)
                    else:
                        rec = reconstruct(bt, labels, kind)
                        y = torch.as_tensor(targets[rr], device=device)-rec+old
                    wanted = torch.as_tensor(desired[em]-pred[em], dtype=torch.float32, device=device)
                    wanted += (f*old[:, None, :]).sum(2)
                    candidate = torch.einsum('bnw,kw->bnk', f, bt[g])
                    loss = (wt[:, :, None]*(candidate-wanted[:, :, None])**2).sum(1)
                    loss += torch.as_tensor(penalty[rr], dtype=torch.float32, device=device)[:, None]*(y[:, None, :]-bt[g][None, :, :]).square().sum(2)
                    best = loss.argmin(1)
                    # Do not change labels on exact/effectively equal minima.
                    old_loss = loss[torch.arange(len(rr), device=device), labels[:, g].long()]
                    best_loss = loss[torch.arange(len(rr), device=device), best]
                    best = torch.where(best_loss < old_loss, best, labels[:, g].long())
                    codes[ids, g] = best.cpu().numpy().astype(np.uint8)
            proposed = predict(pools, codes, features, books, kind, device)
            after = objective(pools, proposed, codes, books, kind, nodes, targets, penalty, center=center)
            accepted = after['total'] <= before['total']
            changed = int(np.count_nonzero(codes[:, g] != original))
            if accepted: pred = proposed
            else: codes[:, g] = original
            history.append(dict(group=g, accepted=accepted, changed=changed, before=before, after=after))
            print(f'[mm-{kind}] group={g} changed={changed} accepted={accepted}', flush=True)
    return history

