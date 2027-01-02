int main()
{
  __CPROVER_assert(
    __CPROVER_exists { unsigned i; (i < 3) && __builtin_clz(i) >= 30 },
    "exists");
  return 0;
}
