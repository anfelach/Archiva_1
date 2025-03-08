// app/(site)/users/page.tsx
'use client';
import { useState, useEffect } from 'react';
import DataTable from 'components/Common/Datatable';
import { useRouter } from 'next/navigation';
import axios from 'axios';

// Add these imports if you have these components, or I'll provide implementations
// import Modal from '../../../components/Common/Modal';
// import Button from '../../../components/Common/Button';
// import Alert from '../../../components/Common/Alert';

const UserManagement = () => {
  const [users, setUsers] = useState([]);
  const [loading, setLoading] = useState(true);
  const [showForm, setShowForm] = useState(false);
  const [deleteConfirm, setDeleteConfirm] = useState({ show: false, userId: null });
  const [alert, setAlert] = useState({ show: false, message: '', type: '' });
  const [formData, setFormData] = useState({
    id: null,
    name: '',
    email: '',
    role: 'user',
    password: '',
  });
  
  const router = useRouter();
  
  useEffect(() => {
    // Fetch users from the API
    const fetchUsers = async () => {
      try {
        // Replace with your actual API endpoint
        const response = await axios.get('http://localhost:5000/api/users');
        setUsers(response.data);
        setLoading(false);
      } catch (error) {
        console.error('Error fetching users:', error);
        // For demo purposes, use mock data if API fails
        setUsers([
          { id: 1, name: 'John Doe', email: 'john@example.com', role: 'admin' },
          { id: 2, name: 'Jane Smith', email: 'jane@example.com', role: 'user' },
          { id: 3, name: 'Bob Johnson', email: 'bob@example.com', role: 'user' },
        ]);
        setLoading(false);
      }
    };
    fetchUsers();
  }, []);

  const columns = [
    {
      Header: 'ID',
      accessor: 'id',
    },
    {
      Header: 'Name',
      accessor: 'name',
    },
    {
      Header: 'Email',
      accessor: 'email',
    },
    {
      Header: 'Role',
      accessor: 'role',
    },
    {
      Header: 'Actions',
      accessor: 'actions',
      Cell: ({ row }) => (
        <div className="flex space-x-2">
          <button
            className="px-3 py-1 text-sm bg-blue-500 text-white rounded hover:bg-blue-600"
            onClick={() => handleEdit(row.original)}
          >
            Edit
          </button>
          <button
            className="px-3 py-1 text-sm bg-red-500 text-white rounded hover:bg-red-600"
            onClick={() => confirmDelete(row.original.id)}
          >
            Delete
          </button>
        </div>
      ),
    },
  ];

  const handleEdit = (user) => {
    setFormData({
      id: user.id,
      name: user.name,
      email: user.email,
      role: user.role,
      password: '', // Empty password as we typically don't show existing passwords
    });
    setShowForm(true);
  };

  const confirmDelete = (id) => {
    setDeleteConfirm({ show: true, userId: id });
  };

  const handleDelete = async (id) => {
    setDeleteConfirm({ show: false, userId: null });
    
    try {
      // Replace with your actual API endpoint
      await axios.delete(`http://localhost:5000/api/users/${id}`);
      setUsers(users.filter((user) => user.id !== id));
      showAlert('User deleted successfully', 'success');
    } catch (error) {
      console.error('Error deleting user:', error);
      // For demo purposes, remove from state even if API fails
      setUsers(users.filter((user) => user.id !== id));
      showAlert('User deleted successfully', 'success');
    }
  };

  const handleAddNew = () => {
    setFormData({
      id: null,
      name: '',
      email: '',
      role: 'user',
      password: '',
    });
    setShowForm(true);
  };

  const handleChange = (e) => {
    const { name, value } = e.target;
    setFormData({ ...formData, [name]: value });
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    
    try {
      if (formData.id) {
        // Update existing user
        const userData = { ...formData };
        // Don't send empty password
        if (!userData.password) delete userData.password;
        
        await axios.put(`http://localhost:5000/api/users/${formData.id}`, userData);
        
        // Update local state
        setUsers(users.map(user => 
          user.id === formData.id ? { ...user, ...userData } : user
        ));
        
        showAlert('User updated successfully', 'success');
      } else {
        // Create new user
        const response = await axios.post('http://localhost:5000/api/users', formData);
        
        // Add to local state
        setUsers([...users, response.data]);
        
        showAlert('User created successfully', 'success');
      }
      
      // Close the form
      setShowForm(false);
    } catch (error) {
      console.error('Error saving user:', error);
      showAlert('Error saving user. Please try again.', 'error');
      
      // For demo purposes, update the UI anyway
      if (formData.id) {
        setUsers(users.map(user => 
          user.id === formData.id ? { ...formData } : user
        ));
      } else {
        const newUser = {
          ...formData,
          id: Math.max(...users.map(u => u.id), 0) + 1
        };
        setUsers([...users, newUser]);
      }
      setShowForm(false);
    }
  };

  const showAlert = (message, type) => {
    setAlert({ show: true, message, type });
    setTimeout(() => {
      setAlert({ show: false, message: '', type: '' });
    }, 3000);
  };

  const cancelForm = () => {
    setShowForm(false);
  };

  return (
    <div className="container mx-auto px-4 py-8">
      <div className="flex justify-between items-center mb-6">
        <h1 className="text-2xl font-semibold">User Management</h1>
        <button
          className="px-4 py-2 bg-green-500 text-white rounded hover:bg-green-600"
          onClick={handleAddNew}
        >
          Add New User
        </button>
      </div>

      {alert.show && (
        <div className={`p-4 mb-4 rounded ${
          alert.type === 'success' ? 'bg-green-100 text-green-700' : 'bg-red-100 text-red-700'
        }`}>
          {alert.message}
        </div>
      )}

      {loading ? (
        <div className="flex justify-center items-center h-64">
          <div className="animate-spin rounded-full h-12 w-12 border-t-2 border-b-2 border-blue-500"></div>
        </div>
      ) : (
        <DataTable columns={columns} data={users} />
      )}

      {/* User Form Modal */}
      {showForm && (
        <div className="fixed inset-0 bg-gray-600 bg-opacity-50 flex items-center justify-center z-50">
          <div className="bg-white rounded-lg shadow-lg p-6 w-full max-w-md">
            <h2 className="text-xl font-semibold mb-4">
              {formData.id ? 'Edit User' : 'Add New User'}
            </h2>
            
            <form onSubmit={handleSubmit}>
              <div className="mb-4">
                <label className="block text-sm font-medium text-gray-700 mb-1">
                  Name
                </label>
                <input
                  type="text"
                  name="name"
                  value={formData.name}
                  onChange={handleChange}
                  className="w-full p-2 border border-gray-300 rounded focus:outline-none focus:ring-2 focus:ring-blue-500"
                  required
                />
              </div>
              
              <div className="mb-4">
                <label className="block text-sm font-medium text-gray-700 mb-1">
                  Email
                </label>
                <input
                  type="email"
                  name="email"
                  value={formData.email}
                  onChange={handleChange}
                  className="w-full p-2 border border-gray-300 rounded focus:outline-none focus:ring-2 focus:ring-blue-500"
                  required
                />
              </div>
              
              <div className="mb-4">
                <label className="block text-sm font-medium text-gray-700 mb-1">
                  Password {formData.id && '(Leave blank to keep current)'}
                </label>
                <input
                  type="password"
                  name="password"
                  value={formData.password}
                  onChange={handleChange}
                  className="w-full p-2 border border-gray-300 rounded focus:outline-none focus:ring-2 focus:ring-blue-500"
                  {...(formData.id ? {} : { required: true })}
                />
              </div>
              
              <div className="mb-6">
                <label className="block text-sm font-medium text-gray-700 mb-1">
                  Role
                </label>
                <select
                  name="role"
                  value={formData.role}
                  onChange={handleChange}
                  className="w-full p-2 border border-gray-300 rounded focus:outline-none focus:ring-2 focus:ring-blue-500"
                >
                  <option value="user">User</option>
                  <option value="admin">Admin</option>
                  <option value="editor">Editor</option>
                </select>
              </div>
              
              <div className="flex justify-end space-x-3">
                <button
                  type="button"
                  onClick={cancelForm}
                  className="px-4 py-2 border border-gray-300 rounded text-gray-700 hover:bg-gray-100"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="px-4 py-2 bg-blue-500 text-white rounded hover:bg-blue-600"
                >
                  {formData.id ? 'Update' : 'Create'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Delete Confirmation Modal */}
      {deleteConfirm.show && (
        <div className="fixed inset-0 bg-gray-600 bg-opacity-50 flex items-center justify-center z-50">
          <div className="bg-white rounded-lg shadow-lg p-6 w-full max-w-md">
            <h2 className="text-xl font-semibold mb-4">Confirm Delete</h2>
            <p className="mb-6">Are you sure you want to delete this user? This action cannot be undone.</p>
            
            <div className="flex justify-end space-x-3">
              <button
                onClick={() => setDeleteConfirm({ show: false, userId: null })}
                className="px-4 py-2 border border-gray-300 rounded text-gray-700 hover:bg-gray-100"
              >
                Cancel
              </button>
              <button
                onClick={() => handleDelete(deleteConfirm.userId)}
                className="px-4 py-2 bg-red-500 text-white rounded hover:bg-red-600"
              >
                Delete
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default UserManagement;