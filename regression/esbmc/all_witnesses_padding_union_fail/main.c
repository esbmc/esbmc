/* A union member that is not padding holds the padding of another. */
struct s
{
  char x;
  int y;
};
union u
{
  struct s s;
  unsigned char b[8];
};
static union u v;
int main(void)
{
  struct s a;
  __ESBMC_assume(a.x == 1 && a.y == 2);
  v.s = a;
  __ESBMC_assume(v.b[2] == 0 && v.b[3] == 0);
  __ESBMC_assert(v.b[1] < 5 || v.b[1] > 6, "byte of a union");
  return 0;
}
