/* GitHub #13310: p follows q, which the loop reassigns, so the havoc covers b
 * and leaves a alone. */
struct s
{
  int f;
};
int main()
{
  struct s a = {0}, b = {0};
  struct s *q = &a;
  int *p = &a.f;
  int i = 0;
  __ESBMC_loop_invariant(0 <= i && i <= 3 && (b.f == 0 || b.f == 5));
  while (i < 3)
  {
    q = &b;
    p = &q->f;
    *p = 5;
    i++;
  }
  __ESBMC_assert(a.f == 0 && (b.f == 0 || b.f == 5), "only b changes");
}
