union __attribute__((packed, aligned(4))) U
{
  char c;
  int i;
};

int main(void)
{
  _Alignas(8) char buf[16] = {0};
  union U *p = (union U *)(buf + 4);
  p->i = 1;
}
