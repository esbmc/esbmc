struct S { int a; int b; };
struct S s;

int main(void)
{
  __CPROVER_assert(__CPROVER_r_ok(&s.b, sizeof(int)), "b is readable");
  __CPROVER_assert(__CPROVER_r_ok(&s.a, 2 * sizeof(int)), "a and b are readable");
  return 0;
}
