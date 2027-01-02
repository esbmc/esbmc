// Havocking s for the write to s.v takes the target from s.q as well.
struct S
{
  int v;
  int *q;
};
int main(void)
{
  int a[20] = {0};
  int i = 0;
  struct S s = {0, &a[3]};
  struct S *r = &s;
  __ESBMC_loop_invariant(i >= 0 && i <= 8);
  while (i < 8)
  {
    r->v = i;
    i++;
  }
  *s.q = 1;
  __ESBMC_assert(a[3] == 0, "a[3]");
}
