#include <span>
int main(){ int a[4]={1,2,3,4}; std::span<int> s(a,4); auto t=s.subspan(0,2); int x=*t.end(); (void)x; return 0; }
