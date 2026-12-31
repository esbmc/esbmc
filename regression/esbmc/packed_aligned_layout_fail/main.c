struct __attribute__((packed, aligned(16))) S
{
  char c;
  int i;
};

int main(void)
{
  struct S s;
  *(double *)&s = 1.0;
  int *p = &s.i; // at offset 1, whatever the alignment of the struct
  *p = 1;
}
