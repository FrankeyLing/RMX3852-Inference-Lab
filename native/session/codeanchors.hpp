#pragma once
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
namespace rapidcode {
using std::string;
inline bool asciiLetter(char c) {
    return (c>='A' && c<='Z')||(c>='a' && c<='z')||c=='_';
}
inline bool digit(char c){return c>='0'&&c<='9';}
struct Ref {size_t at,end,token; string term;};
struct Weight {unsigned count=0;int score=0;};
inline string select(const string &s,const std::vector<uint32_t> &ends){
   if(ends.size()<4096||s.empty()||s.size()!=ends.back())return "";
   std::vector<Ref> words;
   std::unordered_map<string,Weight> stats;
   size_t tok=0;
   for(size_t i=0;i<s.size();){
      if(!asciiLetter(s[i])){++i;continue;}
      const auto start=i;
      while(i<s.size()&&(digit(s[i])||asciiLetter(s[i])))++i;
      if(i-start<3||i-start>128)continue;
      while(tok<ends.size()&&ends[tok]<=start)++tok;
      if(tok==ends.size())break;
      string term=s.substr(start,i-start);
      auto &w=stats[term];++w.count;
      if(tok+166>=ends.size()||tok<70)w.score=std::max(w.score,tok+166>=ends.size()?3:1);
      words.push_back({start,i,tok,std::move(term)});
   }
   std::vector<double> scores((ends.size()+255)/256);
   for(const auto &r:words){
      const size_t block=r.token/256;
      if(block<2||block+2>=scores.size())continue;
      auto w=stats.find(r.term)->second;
      if(!w.score||w.count>128||w.count<2)continue;
      size_t pos=r.end;
      while(pos<s.size()&&(s[pos]==' '||s[pos]=='\t'))++pos;
      bool definition=pos<s.size()&&(s[pos]=='='||s[pos]==':');
      bool declared=(r.at>=4&&s.compare(r.at-4,4,"def ")==0)||(r.at>=6&&s.compare(r.at-6,6,"class ")==0);
      double base=w.score*(1.0+std::min(32.,double(r.term.size()))/12.)/std::sqrt(double(w.count));
      if(declared||definition)base*=3;
      scores[block]+=base;
      if(r.token%256>235&&block+1<scores.size())scores[block+1]+=base*.30;
   }
   std::vector<int> blocks;
   for(size_t i=2;i<scores.size();++i)if(scores[i]>0)blocks.push_back(int(i));
   std::stable_sort(blocks.begin(),blocks.end(),[&](int a,int b){return scores[a]>scores[b];});
   string selected;
   for(size_t i=0;i<std::min(size_t(16),blocks.size());++i){
       if(i)selected+=',';
       selected+=std::to_string(blocks[i]);
   }
   return selected;
}
}