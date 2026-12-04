int main()
{
  __builtin_trap();
  __ESBMC_assert(0, "fails");
}
