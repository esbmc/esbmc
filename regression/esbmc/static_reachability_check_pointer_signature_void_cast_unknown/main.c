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
struct s1
{
  void (*f)(int);
};
struct s2
{
  void (*f)(int, int);
};
int main(void)
{
  struct s1 a = {one};
  void *v = &a;
  struct s2 *b = v;
  b->f(1, 2);
  return 0;
}
