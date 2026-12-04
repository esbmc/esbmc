unsigned nondet_uint(void);
int main()
{
  unsigned x = nondet_uint();
  return x || __builtin_ctz(x);
}
