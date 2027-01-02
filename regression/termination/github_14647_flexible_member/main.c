/* The loop ends. The type of `d` gives it no elements, so it is compared
   whole: element by element, every state would look the same. */
struct s
{
  int n;
  unsigned char d[];
};
struct s v = {1, {0, 0, 0}};
int main(void)
{
  while (v.d[1] < 4)
    v.d[1]++;
  return 0;
}
