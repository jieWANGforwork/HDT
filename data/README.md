# HDT datasets

Place the training and test replay buffers under `data/processed/` as shown
below. The repository includes item tables and popularity lists. Supply the
replay buffers and any required similarity matrices separately.

See the [configuration table](processed/MANIFEST.md) for the filenames used
by each experiment and the [data format](../docs/data.md) for required columns.

```text
data/processed/reddit/
  item_data.csv
  pop_items.npy
  less_items.npy
  goal_tfidf.npy
  train_test/
    pop_items.npy
    less_items.npy
    train_session_df_replay_buffer_nov2_user.df
    test_session_df_replay_buffer_nov2_users_h.df
    embs_sims.npy

data/processed/xing/
  item_data.csv
  train_data.csv
  valid_data.csv
  test_data.csv
  pop_items.npy
  less_items.npy
  train_session_df_replay_buffer_nov.df
  test_session_df_replay_buffer.df

data/processed/lfm/
  train_test/
    item_data.csv
    pop_items.npy
    less_items.npy
    train_session_df_replay_buffer_nov_users.df
    test_session_df_replay_buffer_nov_users_h.df

data/processed/lfmalbum/
  train_test/
    item_data.csv
    pop_items.npy
    less_items.npy
    train_session_df_replay_buffer_nov3_user.df
    test_session_df_replay_buffer_nov_users_h3.df
```
