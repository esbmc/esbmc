int g;
struct S
{
  S()
  {
    g = 3;
  }
  ~S()
  {
    g = 4;
  }
};
S s;
int main()
{
  __ESBMC_assert(1, "holds");
}
