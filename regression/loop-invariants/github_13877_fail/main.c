/* GitHub #13877: the write through the copied pointer breaks the invariant. */
unsigned long nondet_ulong(void);
void a(int *p)
{
  int *q = p;
  *q = 7;
}
int main(void)
{
  unsigned long n = nondet_ulong(), i = 0;
  int c = 0;
  __ESBMC_loop_invariant(i <= n && c == 0);
  while (i < n)
  {
    a(&c);
    i++;
  }
  __ESBMC_assert(i == n, "end");
}
