/* GitHub #13310: the loop assigns another global pointer, not the one it writes
 * through. */
unsigned nondet_uint();
int a[4], b[2];
int *g = a;
int *last;
int main()
{
  unsigned n = nondet_uint(), i = 0;
  __ESBMC_loop_invariant(i <= n);
  while (i < n)
  {
    last = a;
    g[1] = 5;
    i++;
  }
  __ESBMC_assert(b[1] == 0 && i == n, "b");
}
