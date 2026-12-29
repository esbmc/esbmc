/* Reading a byte at a symbolic index casts the whole element to an integer. */
struct s
{
  char x;
  int y;
};
struct s a[4];
int nondet_int();
int main(void)
{
  struct s b;
  int i = nondet_int(), k = nondet_int();
  __ESBMC_assume(i == 0 && k == 0 && b.x == 1 && b.y == 5);
  a[i] = b;
  unsigned char *q = (unsigned char *)&a[k];
  __ESBMC_assume(q[2] == 0 && q[3] == 0);
  __ESBMC_assert(q[1] < 5 || q[1] > 6, "padding byte");
  return 0;
}
