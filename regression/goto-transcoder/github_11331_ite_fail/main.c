unsigned nondet_uint(void);
int main()
{
  unsigned x = nondet_uint();
  return x ? 0 : __builtin_clz(x);
}
