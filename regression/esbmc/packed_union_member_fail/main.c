union __attribute__((packed)) U
{
  int i;
  char c[5];
};

int main(void)
{
  union U a[2] = {0}, *p = &a[1];
  p->i = 7;
  int *q = &p->i; // drops what the compiler knows about the alignment
  *q = 8;
}
