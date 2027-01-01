/* GitHub #13877: a callee copies its pointer parameter before it writes. */
unsigned long nondet_ulong(void);
struct s
{
  int k;
  int v;
};
void a(int *p)
{
  int *q = p;
  *q = 7;
}
void b(struct s *p)
{
  int *q = &p->v;
  int *r = q;
  a(r);
}
int main(void)
{
  unsigned long n = nondet_ulong(), i = 0;
  int c = 0;
  struct s d = {1, 2};
  __ESBMC_loop_invariant(i <= n && (i == 0 || (c == 7 && d.v == 7)));
  while (i < n)
  {
    a(&c);
    b(&d);
    i++;
  }
  __ESBMC_assert(n == 0 || (c == 7 && d.v == 7), "written");
}
