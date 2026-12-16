// --fms-extensions accepts an anonymous struct member, as -fms-extensions does.
struct s1
{
  int type;
};

struct s2
{
  struct s1;
  char ch;
};

int main(void)
{
  struct s2 s;
  s.type = 3;
  s.ch = 'a';
  __ESBMC_assert(
    s.type == 3 && s.ch == 'a', "anonymous member keeps its value");
  return 0;
}
