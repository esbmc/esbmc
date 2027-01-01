/* GitHub #13877: the callee gets the address as an integer. */
void a(unsigned long p)
{
  *(int *)p = 7;
}
int main(void)
{
  int c = 0, i = 0;
  __ESBMC_loop_invariant(0 <= i && i <= 3);
  while (i < 3)
  {
    a((unsigned long)&c);
    i++;
  }
  __ESBMC_assert(c == 0, "c untouched");
}
