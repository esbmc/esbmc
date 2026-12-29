/* GitHub #13310: the recursive call reassigns the pointer. */
int b[2];
int a[2];
int *g = a;
int n;
void f(int d)
{
  int i = 0;
  __ESBMC_loop_invariant(0 <= i && i <= 3);
  while (i < 3)
  {
    if (d > 0)
    {
      f(d - 1);
    }
    *g = 5;
    i++;
  }
  g = &b[1];
}
int main()
{
  f(1);
  __ESBMC_assert(b[1] == 0, "b");
}
