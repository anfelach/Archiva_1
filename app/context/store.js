// app/context/store.js
import { configureStore } from '@reduxjs/toolkit';
import { combineReducers } from 'redux';
import { persistReducer, persistStore } from 'redux-persist';
import storage from 'redux-persist/lib/storage';

// Auth Slice
import { createSlice } from '@reduxjs/toolkit';

const initialState = {
  isAuthenticated: false,
  user: null,
};

// Hardcoded users for authentication
const users = [
  { id: 1, username: 'admin@gmail.com', password: 'admin123' },
  { id: 2, username: 'user', password: 'user123'},
];

export const authSlice = createSlice({
  name: 'auth',
  initialState,
  reducers: {
    login: (state, action) => {
      const { username, password } = action.payload;
      const user = users.find(
        (u) => u.username === username && u.password === password
      );
      
      if (user) {
        state.isAuthenticated = true;
        state.user = { id: user.id, username: user.username};
      }
    },
    logout: (state) => {
      state.isAuthenticated = false;
      state.user = null;
    },
  },
});

export const { login, logout } = authSlice.actions;

// Root reducer
const rootReducer = combineReducers({
  auth: authSlice.reducer,
});

// Configure persistence
const persistConfig = {
  key: 'root',
  storage,
  whitelist: ['auth'],
};

const persistedReducer = persistReducer(persistConfig, rootReducer);

// Create store
export const store = configureStore({
  reducer: persistedReducer,
  middleware: (getDefaultMiddleware) =>
    getDefaultMiddleware({
      serializableCheck: false,
    }),
});

export const persistor = persistStore(store);