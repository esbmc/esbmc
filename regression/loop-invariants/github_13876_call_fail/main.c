static _Bool inv(int *p, int *a, int *b, int i) { return 0 <= i && i <= 3 && (p == a || p == b); }
int main(void)
{
  int a = 0, b = 0, i = 0;
  int *pa = &a, *pb = &b, *p = pa;
  __ESBMC_loop_invariant(inv(p, pa, pb, i));
  while (i < 3)
  {
    int *next = i % 2 ? pa : pb;
    *p = 7;
    __ESBMC_assert(a == 0, "a is not written");
    p = next;
    i++;
  }
  __ESBMC_assert(i == 3, "end");
}
