#include <span>
int main(){ int a[8]={1,2,3,4}; std::span<int> s(a,4); int x=*s.end(); (void)x; return 0; }
