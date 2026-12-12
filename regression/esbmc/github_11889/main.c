// The nondet intrinsics for long long return long long without a declaration
// in the program (#11889).
#include <assert.h>

int main(void)
{
  assert(sizeof(nondet_longlong()) == sizeof(long long));
  assert(sizeof(nondet_ulonglong()) == sizeof(long long));
  assert(sizeof(__VERIFIER_nondet_longlong()) == sizeof(long long));
  assert(sizeof(__VERIFIER_nondet_ulonglong()) == sizeof(long long));
  assert(nondet_ulonglong() * 0 - 1 > 0);
  assert(__VERIFIER_nondet_ulonglong() * 0 - 1 > 0);
  return 0;
}
