struct S
{
  int a;
};
int f();

int main(void)
{
  struct S s = {1};
  int r = f(s);
  __ESBMC_assert(r == 3, "three");
}

int f(int a)
{
  return 3;
}
