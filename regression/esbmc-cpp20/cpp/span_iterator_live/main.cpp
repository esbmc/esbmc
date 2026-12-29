#include <span>
#include <cassert>
int main(){ int a[4]={1,2,3,4}; std::span<int> s(a,4); int sum=0;
 for(auto it=s.begin(); it!=s.end(); ++it) sum+=*it;
 auto t=s.subspan(1,2); assert(*t.begin()==2 && *(t.end()-1)==3 && t[1]==3);
 assert(t.end()-t.begin()==2);
 int *p=s.begin(); assert(p==a);
 const std::span<const int> c(a,4); assert(*c.begin()==1);
 assert(sum==10); return 0; }
