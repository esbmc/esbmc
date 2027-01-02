/* GitHub #13354: no member of union v holds a pointer, so storing its integer
 * member cannot change so->p, and the invariant still covers the loop. */
union v
{
  int x;
  unsigned long l;
};
struct s
{
  int *p;
};
int main()
{
  int a[2] = {0};
  struct s o = {a};
  struct s *so = &o;
  union v w;
  union v *sw = &w;
  int i = 0;
  __ESBMC_loop_invariant(0 <= i && i <= 3 && (i == 0 || a[0] == 5));
  while (i < 3)
  {
    sw->l = (unsigned long)i;
    *so->p = 5;
    i++;
  }
  __ESBMC_assert(a[0] == 5, "a[0] written");
}
