#include "cache_core.h"
int main(int argc,char** argv){try{
 if(argc!=3){std::cerr<<"Usage: remora_graph_offsets GRAPH OUTPUT\n";return 2;}
 const std::filesystem::path out(argv[2]);
 Require(!std::filesystem::exists(out),"offset output already exists");
 if(!out.parent_path().empty())std::filesystem::create_directories(out.parent_path());
 BuildOffsets(argv[1],argv[2]);return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
