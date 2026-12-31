/* GitHub #13310: the write goes through a cast void pointer, which the loop
 * leaves alone. */
unsigned nondet_uint();
int a[4], b[2];
int main()
{
  void *v = a;
  unsigned n = nondet_uint(), i = 0;
  __ESBMC_loop_invariant(i <= n);
  while (i < n)
  {
    *(int *)v = 5;
    i++;
  }
  __ESBMC_assert(b[1] == 0 && i == n, "b");
}
