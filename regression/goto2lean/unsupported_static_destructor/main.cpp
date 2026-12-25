struct S
{
  ~S()
  {
    __ESBMC_assert(0, "fails after main");
  }
};
S s;
int main()
{
}
