#include <stdio.h>

#define MAX_SIZE 100

struct expenses
{
  char category[MAX_SIZE];
  float amount;
};

int main()
{
  int n;
  float total_amount = 0;
  scanf("%d", &n);
  struct expenses e[n];

  for (int i = 0; i < n; i++)
  {
    scanf("%s", e[i].category);
    scanf("%f", &e[i].amount);
    total_amount += e[i].amount;
  }

  for (int i = 0; i < n; i++)
    printf("%s\t\t%.2f\n", e[i].category, e[i].amount);

  printf("\nTotal Expenses: %.2f\n", total_amount);
  return 0;
}
