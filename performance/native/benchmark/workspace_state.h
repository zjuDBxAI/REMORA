#pragma once
#include "ours/flat_visited.h"
#include "ours/reusable_candidate_pool.h"
namespace search_workspace {
enum class Engine {Reference,Visited,Workspace,Queue,VisitedQueue};
static Engine engine=Engine::Reference;
struct Worker {
  ours::FlatVisited<> visited;
  std::unique_ptr<Buffer> graph,vector;
  std::vector<Candidate> candidates;
  std::vector<uint32_t> fresh;
  std::vector<uint8_t> keep;
  std::vector<float> scores,corrections,raw_values;
  size_t Bytes()const {
    return sizeof(*this)+visited.storage_bytes()+candidates.capacity()*sizeof(Candidate)+fresh.capacity()*4+keep.capacity()+
      (scores.capacity()+corrections.capacity()+raw_values.capacity())*4+(graph?graph->n:0)+(vector?vector->n:0);
  }
};
static std::vector<std::unique_ptr<Worker>> workers;
static thread_local size_t worker_slot=0;
static void Initialize(const std::string& mode,size_t threads,size_t graph_bytes,size_t vector_bytes,size_t dim,size_t degree) {
  if(mode=="reference")engine=Engine::Reference;
  else if(mode=="visited")engine=Engine::Visited;
  else if(mode=="workspace")engine=Engine::Workspace;
  else if(mode=="visited-queue")engine=Engine::VisitedQueue;
  else if(mode=="queue")engine=Engine::Queue;
  else throw std::invalid_argument("invalid search engine "+mode);
  if(engine==Engine::Reference)return;
  workers.resize(threads);
  for(auto& slot:workers) {
    slot=std::make_unique<Worker>();
    if(engine!=Engine::Visited && engine!=Engine::VisitedQueue) {
      slot->graph=std::make_unique<Buffer>(graph_bytes);slot->vector=std::make_unique<Buffer>(vector_bytes);
      slot->keep.reserve(degree);slot->fresh.reserve(degree);slot->scores.reserve(degree);slot->corrections.reserve(degree);slot->raw_values.resize(dim);
    }
  }
}
static Worker& Get() {return *workers.at(worker_slot);}
static size_t Bytes(){size_t n=0;for(const auto& w:workers)n+=w->Bytes();return n;}
}
