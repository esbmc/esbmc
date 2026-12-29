/* GitHub #13354: the loop changes so->p through the union's integer member. */
union u
{
  int *p;
  unsigned long l;
};
int main()
{
  int a[2] = {0}, b[2] = {0};
  union u o;
  o.p = a;
  union u *so = &o;
  int i = 0;
  __ESBMC_loop_invariant(0 <= i && i <= 3);
  while (i < 3)
  {
    so->l = (unsigned long)&b[1];
    *so->p = 5;
    i++;
  }
  __ESBMC_assert(b[1] == 0, "b");
}
