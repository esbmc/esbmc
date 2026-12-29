unsigned nondet_uint(void);
int main()
{
  unsigned x = nondet_uint();
  return __builtin_clz(x);
}
