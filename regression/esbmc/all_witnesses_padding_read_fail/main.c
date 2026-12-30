/* The run depends on a padding byte, so its two values are two witnesses. */
struct s
{
  char x;
  int y;
};
int main(void)
{
  struct s a, b;
  __ESBMC_assume(a.x == 1 && a.y == 2);
  b = a;
  unsigned char *p = (unsigned char *)&b;
  __ESBMC_assume(p[2] == 0 && p[3] == 0);
  __ESBMC_assert(p[1] < 5 || p[1] > 6, "padding byte");
  return 0;
}
