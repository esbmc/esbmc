/* GitHub #13310: the loop reassigns the pointer under the cast. */
void set(int *p)
{
  *p = 5;
}
int main()
{
  int a = 0, b = 0, i = 0;
  char *q = (char *)&a;
  __ESBMC_loop_invariant(0 <= i && i <= 3);
  while (i < 3)
  {
    q = (char *)&b;
    set((int *)q);
    i++;
  }
  __ESBMC_assert(b == 0, "b untouched");
}
