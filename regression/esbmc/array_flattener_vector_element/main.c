#include <assert.h>
int nondet_int();
int main(){
  __attribute__((__vector_size__(16))) int a[1] = {};
  int c = nondet_int();
  if (c) a[0][0] = c;
  assert(a[0][0] == 0);
  return 0;
}
