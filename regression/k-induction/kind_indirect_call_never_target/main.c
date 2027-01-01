#include <assert.h>

unsigned nondet_uint(void);
void h(void)
{
}

void (*other)(void) = h;
extern void (*hook)(int);
int arr[4];

// No function flows into hook, so the base case skips the call too and it must
// not cost the inductive step, also when a claim is put before it.
int main(void)
{
  unsigned n = nondet_uint(), i = 0;
  while (i < n)
    i++;
  hook(arr[n % 4]);
  assert(i == n);
}
