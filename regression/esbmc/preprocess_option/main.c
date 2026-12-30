#define TWICE(x) ((x) + (x))
#ifndef SIZE
#  define SIZE 1
#endif

int array[SIZE];
int value = TWICE(3);

int main(void)
{
  return 0;
}
