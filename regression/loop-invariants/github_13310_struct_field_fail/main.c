/* GitHub #13310: the pointer is a field the loop reassigns. */
struct s
{
  int *p;
  int k;
};
int main()
{
  int a = 0, b = 0, i = 0;
  struct s s = {&a, 0};
  __ESBMC_loop_invariant(0 <= i && i <= 3);
  while (i < 3)
  {
    s.p = &b;
    *s.p = 5;
    i++;
  }
  __ESBMC_assert(b == 0, "b untouched");
}
