#include <stdio.h>

#define MAX_SIZE 100

struct expenses
{
  float amount;
};

int main()
{
  int n;
  float total_amount = 0;
  char category[MAX_SIZE];
  scanf("%d", &n);
  if (n <= 0 || n > 10)
    return 0;
  struct expenses e[n];

  for (int i = 0; i < n; i++)
  {
    scanf("%99s", category);
    scanf("%f", &e[i].amount);
    total_amount += e[i].amount;
  }

  for (int i = 0; i < n; i++)
    printf("%.2f\n", e[i].amount);

  printf("\nTotal Expenses: %.2f\n", total_amount);
  return 0;
}
