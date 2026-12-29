// Under --fms-extensions an anonymous struct member reads back what was stored.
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
  __ESBMC_assert(s.type == 4, "anonymous member holds 4");
  return 0;
}
