// The havoc of s covers s.q, which the loop cannot write (#14721).
struct S
{
  int a[4];
  int *q;
};
int main(void)
{
  int b[4] = {0};
  struct S s = {{0}, &b[3]};
  int *r = s.a, i = 0;
  __ESBMC_loop_invariant(i >= 0 && i <= 3 && s.q == &b[3]);
  while (i < 3)
  {
    r[i] = 2;
    i++;
  }
  *s.q = 1;
  __ESBMC_assert(b[3] == 0, "the write after the loop");
}
