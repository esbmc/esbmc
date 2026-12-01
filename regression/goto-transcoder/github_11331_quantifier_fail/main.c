int main()
{
  __CPROVER_assert(
    __CPROVER_forall {
      unsigned i;
      (i < 3) ==> __builtin_clz(i) >= 30
    },
    "clz in a quantifier body");
  return 0;
}
