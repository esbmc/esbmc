int nondet_int();

struct S
{
  int a;
  S()
  {
  }
};

int main()
{
  S *s = new S[2];
  if (nondet_int())
    s[1].a = 1;
  __ESBMC_assert(s[1].a == 1, "a is written on one path only");
  delete[] s;
}
