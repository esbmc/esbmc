void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}
static void one(int a)
{
  reach_error();
}
static void two(int a, int b)
{
}
void (*good)(int, int) = two;
struct ops1
{
  void (*f)(int);
};
struct ops2
{
  void (*f)(int, int);
};
struct a
{
  int n;
  struct ops1 *o;
};
struct b
{
  int n;
  struct ops2 *o;
};
int main(void)
{
  struct ops1 ops = {one};
  struct a x = {0, &ops};
  struct b *y = (struct b *)&x;
  y->o->f(1, 2);
  return 0;
}
