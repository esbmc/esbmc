/* Building structs and arrays from an input is no use of its padding, nor is
   a read on a branch the run does not take. */
struct s
{
  char x;
  int y;
};
struct outer
{
  struct s in[2];
  int z;
};
int nondet_int();
struct outer o[3];
int main(void)
{
  struct s b;
  int i = nondet_int(), k = nondet_int(), n = nondet_int(), r = 0;
  __ESBMC_assume(b.x == 1 && i == 1 && k == 1 && n == 0);
  if (n)
    r = ((unsigned char *)&b)[1];
  for (int j = 0; j < 2; j++)
    o[i + j] = (struct outer){{b, b}, 1};
  __ESBMC_assert(r || o[k].in[k].y < 5 || o[k].in[k].y > 6, "stored member");
  return 0;
}
