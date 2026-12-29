// #12427: --smt-symex-assert proved a claim that fails when the union holds
// an out-of-bounds pointer.
int main()
{
  union { int *p; int *q; } u;
  int arr[2];
  u.p = arr + 100;
  u.q = u.q;
  __ESBMC_assert(u.p != arr + 100, "round trip");
}
