import pandas as pd
import numpy as np
import yfinance as yf
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from sklearn import linear_model


def analysis(ticker1, ticker2, startdate, enddate, testingstart, testingend):
    ticker1_data = yf.download(ticker1, start=startdate, end=enddate)
    ticker2_data = yf.download(ticker2, start=startdate, end=enddate)

    df = pd.concat([ticker1_data['Close'], ticker2_data['Close']], axis = 1)
    df.columns = [ticker1, ticker2]

    print(df)
    return -1
    m, c = calculate_linear_reg()

def calculate_linear_reg(ticker1, ticker2, date):
   pass
def backtest_with_trades(df1, df2, m, c):
  df = pd.concat([df1['Close'], df2['Close']], axis=1)
  df.columns=['XOM', 'CVX']

  spread = df['XOM'].values - m * df['CVX'].values - c
  df['Spread'] = spread

  mean = np.mean(spread)
  std = np.std(spread)

  above = []
  under = []
  # print(df.head())
  for i in range(len(spread)):
    if spread[i] > 1.5 * std + mean:
      above.append(df.index[i])
    elif spread[i] < -1.5 * std + mean:
      under.append(df.index[i])

  # print(above) ##Above means short XOM, Long CVX



  '''Strategy 1 - Combined'''
  res = 0
  spend = 0
  MX_SPEND = 0
  DAYS = 100
  winning_trades = 0
  pnl_list = []
  trade_dates = []
  running_max = 0
  max_drawdown = 0

  drawdown_list = []
  # Combine both strategies into one loop
  all_signals = []

  # Add 'above' signals with strategy type
  for date in above:
      all_signals.append((date, 'above'))

  # Add 'under' signals with strategy type
  for date in under:
      all_signals.append((date, 'under'))

  # Sort by date to process chronologically
  all_signals.sort(key=lambda x: x[0])

  trades_list = []

  for date, strategy in all_signals:
      count = 0
      info = df[df.index == date]

      if strategy == 'above':
          # Buy CVX, Short XOM
          buy = info['CVX'].values[0]
          short = info['XOM'].values[0]
          buy_symbol = 'CVX'
          short_symbol = 'XOM'
      else:  # strategy == 'under'
          # Buy XOM, Short CVX
          buy = info['XOM'].values[0]
          short = info['CVX'].values[0]
          buy_symbol = 'XOM'
          short_symbol = 'CVX'

      # Track spending at entry
      spend += buy - short

      long_margin = buy * 0.5
      short_margin = short * 1.5
      net_cap = long_margin + short_margin - short

      MX_SPEND = max(MX_SPEND, net_cap)

      if spend > net_cap:
          continue
      # Find exit date
      adj_date = date + timedelta(days=DAYS)

      while len(df[df.index == adj_date]) == 0:
          adj_date += timedelta(days=1)
          count += 1
          if count > 20:  # Increased safety limit
              break

      # Skip if no valid exit date found
      if len(df[df.index == adj_date]) == 0:
          print(f"Skipping {date} - no exit date found")
          continue

      # Get exit prices
      later_info = df[df.index == adj_date]
      buy_back = later_info[buy_symbol].values[0]
      short_back = later_info[short_symbol].values[0]

      # Calculate P&L: (sell_price - buy_price) + (short_price - cover_price)
      pnl = (buy_back - buy) + (short - short_back)
      res += pnl
      # print("i am res")
      pnl_list.append(res)
      trade_dates.append(adj_date)


      running_max = max(running_max, res)
      current_drawdown = (res - running_max) / abs(running_max) if running_max != 0 else 0
      running_max = max(running_max, res)
      if running_max != 0:
          current_drawdown = (res - running_max) / abs(running_max)
      else:
          current_drawdown = 0

      max_drawdown = min(max_drawdown, current_drawdown)

      # Store the drawdown for plotting
      drawdown_list.append(current_drawdown * 100)  # Convert to percentage

      if pnl > 0:
        winning_trades += 1

      # Track spending at exit (reverse the positions)
      spend += (short_back - buy_back)  # Opposite of entry
      MX_SPEND = max(MX_SPEND, spend)
      plt.clf()  # Clear the plot first
      plt.plot(trade_dates, pnl_list, 'b-', linewidth=2, marker='o', markersize=4)
      plt.title('Cumulative P&L Over Time')
      plt.ylabel('Cumulative P&L ($)')
      plt.xlabel('Date')
      plt.grid(True, alpha=0.3)
      plt.xticks(rotation=45)
      plt.tight_layout()
      trades_list.append({
            'date': date,
            'strategy': strategy,
            'pnl': pnl,
            'capital_used': net_cap,
            'holding_days': count
        })
  plt.show()

  drawdown_stats = {
    'max_drawdown_pct': max_drawdown * 100,
    'final_return': res,
    'peak_value': running_max
}
  return (res, MX_SPEND, len(all_signals), winning_trades, trades_list, drawdown_stats, drawdown_list)
    # print(f"Final return: {res:.4f}")
    # print(f"Max capital required: {MX_SPEND:.4f}")
    # print(f"Number of trades: {len(all_signals)}")



ticker1 = 'XOM'
ticker2 = 'CVX'
startdate = '2001-01-01'
enddate = '2005-01-01'
testing_startdate = '2006-01-01'
testing_enddate = '2025-01-01'

analysis(ticker1, ticker2, startdate, enddate, testing_startdate, testing_enddate)