unsigned long nondet_ulong(void);
int main()
{
  unsigned long x = nondet_ulong();
  return __builtin_ctzl(x);
}
